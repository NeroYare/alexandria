"""Cliente mínimo para la API REST local de Ollama.

Habla directamente con POST /api/chat (streaming NDJSON) usando solo `requests`.
No contiene lógica de agente: únicamente transporte y parseo de la respuesta.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional

import requests

DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    """Error de conexión o error devuelto por Ollama."""


class OllamaClient:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        model: str = "qwen2.5:3b",
        num_ctx: int = 16384,
        temperature: float = 0.2,
        keep_alive: str = "30m",
        read_timeout: int = 600,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.keep_alive = keep_alive
        # Segundos máximos SIN recibir bytes (la primera carga del modelo puede tardar).
        self.read_timeout = read_timeout

    # ------------------------------------------------------------------ utilidades
    def _conn_msg(self, exc: Exception) -> str:
        return (
            f"No se pudo conectar con Ollama en {self.host} ({type(exc).__name__}). "
            "¿Está corriendo? Inícialo con: ollama serve"
        )

    @staticmethod
    def _extract_error(resp: requests.Response) -> str:
        try:
            data = resp.json()
            if isinstance(data, dict) and data.get("error"):
                return f"Ollama respondió {resp.status_code}: {data['error']}"
        except ValueError:
            pass
        return f"Ollama respondió {resp.status_code}: {resp.text[:300]}"

    # ------------------------------------------------------------------ API
    def list_models(self) -> list[str]:
        """Modelos instalados localmente (GET /api/tags)."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            return sorted(m["name"] for m in resp.json().get("models", []))
        except requests.RequestException as exc:
            raise OllamaError(self._conn_msg(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise OllamaError(f"Respuesta inesperada de /api/tags: {exc}") from exc

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """Una llamada a /api/chat con streaming.

        Devuelve {"content": str, "tool_calls": list, "stats": dict}.
        `on_token` se invoca con cada fragmento de texto a medida que llega.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        if tools:
            payload["tools"] = tools

        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                stream=True,
                timeout=(10, self.read_timeout),
            )
        except requests.ConnectionError as exc:
            raise OllamaError(self._conn_msg(exc)) from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Error de red al llamar a Ollama: {exc}") from exc

        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        stats: dict[str, Any] = {}

        with resp:
            if resp.status_code != 200:
                raise OllamaError(self._extract_error(resp))
            try:
                for raw in resp.iter_lines():
                    if not raw:
                        continue
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise OllamaError(f"Ollama: {chunk['error']}")

                    msg = chunk.get("message") or {}
                    piece = msg.get("content") or ""
                    if piece:
                        content_parts.append(piece)
                        if on_token:
                            on_token(piece)
                    for call in msg.get("tool_calls") or []:
                        tool_calls.append(call)

                    if chunk.get("done"):
                        stats = {
                            k: chunk[k]
                            for k in ("eval_count", "eval_duration", "prompt_eval_count", "total_duration")
                            if k in chunk
                        }
            except requests.RequestException as exc:
                raise OllamaError(f"Se interrumpió la respuesta de Ollama: {exc}") from exc

        return {"content": "".join(content_parts), "tool_calls": tool_calls, "stats": stats}
