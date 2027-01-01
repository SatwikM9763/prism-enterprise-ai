"""Talk to a language model that runs on this computer through Ollama."""

import json
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL_NAME = "qwen3:4b"
# Ollama also keeps recent prompts in memory, which can grow to several GB. Unloading soon after
# the last question gives that memory back to the Mac. Loading again takes a few seconds.
KEEP_LOADED = "2m"
ADDRESS = "http://127.0.0.1:11434"  # This computer only. Nothing is sent to the internet.


class ModelUnavailable(RuntimeError):
    """The model cannot be used right now. The message says how to fix it."""


class LanguageModel(Protocol):
    """Anything that can fill in a JSON form, so tests can use a fake model."""

    @property
    def name(self) -> str: ...

    def complete(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...


class OllamaModel:
    """Temperature 0 and a fixed seed make repeated answers as alike as possible.

    Thinking is off. With it on, this model took 15 to 120 seconds per practice question.
    """

    def __init__(
        self,
        name: str = MODEL_NAME,
        address: str = ADDRESS,
        timeout: int = 180,
    ) -> None:
        self.name = name
        self._address = address
        self._timeout = timeout

    def complete(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        reply = self._request(
            "/api/chat",
            {
                "model": self.name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "format": schema,
                "think": False,
                "stream": False,
                "keep_alive": KEEP_LOADED,
                "options": {"temperature": 0, "seed": 7, "num_ctx": 4096, "num_predict": 600},
            },
        )
        try:
            content = json.loads(reply["message"]["content"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("the model did not return a complete answer") from error
        if not isinstance(content, dict):
            raise ValueError("the model did not return a complete answer")
        return content

    def digest(self) -> str:
        """The exact model version, because a name such as qwen3:4b can be updated."""
        models = self._request("/api/tags").get("models", [])
        return next((m["digest"] for m in models if m["name"] == self.name), "unknown")

    def unload(self) -> None:
        """Free the memory now. The next question loads the model again."""
        self._request("/api/generate", {"model": self.name, "keep_alive": 0})

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(self._address + path, data, {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self._timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 404:
                message = f"The model is not downloaded. Run: ollama pull {self.name}"
            else:
                message = f"Ollama could not run the model (error {error.code})."
            raise ModelUnavailable(message) from error
        except TimeoutError as error:
            raise ValueError("the model took too long to answer") from error
        except (URLError, ConnectionError) as error:
            raise ModelUnavailable("Ollama is not running. Open the Ollama app.") from error
