
from src.evalforge.llm.client import OllamaClient


def main():
    llm = OllamaClient(model="llama3.2:3b")

    prompt = """
    You are an AI engineering assistant.

    Explain what RAG means in AI.
    Answer in no more than 5 sentences.
    """

    print("Sending request to local Ollama model...")

    answer = llm.generate(prompt)

    print("\nModel response:")
    print(answer)


if __name__ == "__main__":
    main()
