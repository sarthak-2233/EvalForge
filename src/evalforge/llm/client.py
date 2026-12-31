
import httpx


class OllamaClient:
    """Client for communicating with a local Ollama server."""

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str) -> str:
        """Send a prompt to Ollama and return its response."""

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": False,
        }

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=120.0,
            )

            response.raise_for_status()

            result = response.json()

            return result["message"]["content"]

        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Could not communicate with Ollama: {exc}"
            ) from exc
