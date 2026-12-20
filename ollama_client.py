"""Cliente mínimo para la API REST local de Ollama.

Habla directamente con POST /api/chat (streaming NDJSON) usando solo `requests`.
No contiene lógica de agente: únicamente transporte y parseo de la respuesta.
"""
from __future__ import annotations

import json
import time
import subprocess
import os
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
        read_timeout: int = 45,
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

    def _kickstart(self) -> None:
        """Corrientazo cuando Ollama se congela: descarga el runner de VRAM o reinicia el daemon."""
        # 1) Intento suave: descargar modelo de VRAM (keep_alive=0)
        try:
            requests.post(
                f"{self.host}/api/generate",
                json={"model": self.model, "keep_alive": 0},
                timeout=4,
            )
            time.sleep(1.0)
            requests.get(f"{self.host}/api/tags", timeout=3).raise_for_status()
            return
        except Exception:  # noqa: BLE001
            pass

        # 2) Intento duro (Windows): matar runner/daemon colgado y relanzar `ollama serve`
        if os.name == "nt":
            for proc in ("ollama_llama_server.exe", "ollama.exe"):
                subprocess.run(["taskkill", "/F", "/IM", proc], capture_output=True, check=False)
            time.sleep(1.0)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            try:
                subprocess.Popen(
                    ["ollama", "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=flags,
                )
            except OSError:
                return
            for _ in range(16):
                time.sleep(0.5)
                try:
                    if requests.get(f"{self.host}/api/tags", timeout=2).status_code == 200:
                        return
                except Exception:  # noqa: BLE001
                    continue

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """Una llamada a /api/chat con streaming y reconexión automática con reinicio de Ollama si se cuelga."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        if tools:
            payload["tools"] = tools

        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        stats: dict[str, Any] = {}

        for attempt in range(2):
            content_parts.clear()
            tool_calls.clear()
            stats.clear()
            try:
                resp = requests.post(
                    f"{self.host}/api/chat",
                    json=payload,
                    headers={"Connection": "close"},
                    stream=True,
                    timeout=(10, self.read_timeout),
                )
            except requests.RequestException as exc:
                if attempt == 0:
                    self._kickstart()
                    continue
                if isinstance(exc, requests.ConnectionError):
                    raise OllamaError(self._conn_msg(exc)) from exc
                raise OllamaError(f"Error de red al llamar a Ollama: {exc}") from exc

            try:
                with resp:
                    if resp.status_code != 200:
                        raise OllamaError(self._extract_error(resp))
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
                return {"content": "".join(content_parts), "tool_calls": tool_calls, "stats": stats}
            except requests.RequestException as exc:
                if attempt == 0 and not content_parts and not tool_calls:
                    self._kickstart()
                    continue
                raise OllamaError(f"Se interrumpió la respuesta de Ollama: {exc}") from exc

        return {"content": "".join(content_parts), "tool_calls": tool_calls, "stats": stats}
