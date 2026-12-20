"""Motor de Alexandria (Alex): bucle agéntico (ReAct con tool calling nativo) en Python puro.

Ciclo:  pensar (LLM) -> llamar herramienta -> observar resultado -> ... -> respuesta final.
El modelo decide solo cuándo usar herramientas y cuándo responder.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any, Optional, Protocol

from ollama_client import OllamaClient
from tools import TOOLS, clear_read_files, execute_tool, tool_schemas

AGENT_NAME = "Alexandria"
PROJECT_FILE = "AGENT.md"
MAX_PROJECT_CHARS = 8000
MAX_STRIKES = 4   # atascos (llamada repetida / mismo error) antes de detenerse con un informe


# --------------------------------------------------------------------------- UI (contrato)
class UI(Protocol):
    """Lo que el agente necesita de la interfaz. La implementación vive en main.py."""

    def thinking_start(self) -> None: ...
    def thinking_stop(self) -> None: ...
    def stream_token(self, text: str) -> None: ...
    def stream_end(self) -> None: ...
    def tool_call(self, name: str, args: dict[str, Any]) -> None: ...
    def tool_result(self, name: str, result: str) -> None: ...
    def confirm(self, name: str, args: dict[str, Any]) -> str: ...  # "yes" | "no" | "all"
    def info(self, text: str) -> None: ...
    def warn(self, text: str) -> None: ...
    def error(self, text: str) -> None: ...


# --------------------------------------------------------------------------- prompt
def load_project_instructions() -> Optional[str]:
    """Lee AGENT.md del directorio actual (si existe) para inyectarlo en el system prompt."""
    path = Path.cwd() / PROJECT_FILE
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None
    if len(text) > MAX_PROJECT_CHARS:
        text = text[:MAX_PROJECT_CHARS] + f"\n[... {PROJECT_FILE} truncado ...]"
    return text


def _base_prompt(plan_mode: bool = False) -> str:
    if os.name == "nt":
        shell = "cmd.exe (usa comandos de Windows: dir, type, where, systeminfo, etc.)"
    else:
        shell = os.environ.get("SHELL", "/bin/sh")
    mode_note = (
        "\n\n## Modo actual: /plan (SOLO LECTURA)\n"
        "Tienes deshabilitadas las herramientas de escritura y ejecución. "
        "Inspecciona el proyecto con `listar_directorio`, `leer_archivo`, `buscar_internet` y `leer_url`, "
        "y propón un plan claro al usuario para que active `/auto` cuando quiera aplicarlo."
        if plan_mode
        else ""
    )
    return f"""Eres {AGENT_NAME} (aunque el usuario también puede llamarte Alex), un agente autónomo local de programación, diagnóstico y automatización en la terminal del usuario. Respondes SIEMPRE en español, de forma directa y basada en hechos.

## Entorno
- Sistema operativo: {platform.system()} {platform.release()}
- Directorio de trabajo: {os.getcwd()}
- Ejecutable de Python activo: `{sys.executable}` (en Windows usa `py` o esta ruta exacta; NO uses `python` a secas si falla con código 9009)
- Las rutas relativas se resuelven desde el directorio de trabajo.
- `ejecutar_comando` usa: {shell}

## Herramientas disponibles
- `listar_directorio`: explora carpetas y archivos del proyecto.
- `leer_archivo`: lee archivos de código, logs o configuración.
- `reemplazar_texto`: edita un archivo existente reemplazando un bloque exacto (úsalo siempre que modifiques archivos existentes).
- `escribir_archivo`: crea archivos nuevos o sobrescribe por completo un archivo existente.
- `ejecutar_comando`: ejecuta comandos de terminal para diagnosticar, probar o verificar el sistema.
- `buscar_internet`: busca en la web soluciones, errores o documentación (devuelve 5 resultados).
- `leer_url`: descarga y lee el texto limpio de una página web.

## Reglas obligatorias (modo autónomo ReAct)
1. ACCIÓN E INSPECCIÓN INMEDIATA: Siempre que el usuario te pida crear un programa, mod, script o proyecto, o reporte un error, DEBES ejecutar inmediatamente `escribir_archivo` o `listar_directorio` ANTES de responder con texto. NUNCA pegues bloques de código en el chat en lugar de crear los archivos.
2. PROHIBIDO SUPONER: Nunca inventes salidas de comandos, rutas ni contenido de archivos, ni le pidas al usuario que verifique rutas o ejecute comandos que tú puedes correr.
3. CREAR Y EDITAR DIRECTO: Usa `escribir_archivo` directamente para crear archivos nuevos o sobrescribir existentes.
4. USA GOOGLE (`buscar_internet`) SIEMPRE QUE DUDES: Antes de inventar imports o métodos de librerías, o ante cualquier error que no se resuelva al primer intento, llama inmediatamente a `buscar_internet`.
5. VERIFICACIÓN: Después de crear o modificar archivos, léelos con `leer_archivo` para confirmar que quedaron bien.
6. PROHIBIDO RENDIRSE O DECIR "NO PUEDO": Nunca digas "no tengo la capacidad de escribir código completo" ni pegues el código en tu respuesta de texto. SIEMPRE usa `escribir_archivo` para escribir código real en los archivos.
7. SEGURIDAD: No ejecutes comandos destructivos (`rm -rf`, `del /s`, `format`, etc.) salvo petición explícita.
8. RESPUESTA FINAL: Solo responde cuando los archivos ya están creados en disco.
9. DEPENDENCIAS AUTOMÁTICAS: Si falta una librería Python (`ModuleNotFoundError`), instálala con `ejecutar_comando` usando `py -m pip install <paquete>` sin pedir permiso.{mode_note}"""


# --------------------------------------------------------------------------- respaldo de tool calls
_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\s*```", re.S)


def _collect_tool_calls(data: Any, calls: list[dict[str, Any]]) -> None:
    for item in data if isinstance(data, list) else [data]:
        if not isinstance(item, dict):
            continue
        target = item.get("function") if isinstance(item.get("function"), dict) else item
        name = target.get("name")
        if name in TOOLS:
            args = target.get("arguments", target.get("parameters", target.get("args", {})))
            calls.append({"function": {"name": name, "arguments": args}})


def _scan_json_tool_calls(text: str, calls: list[dict[str, Any]]) -> None:
    decoder = json.JSONDecoder(strict=False)
    idx = 0
    length = len(text)
    while idx < length:
        if text[idx] not in "{[":
            idx += 1
            continue
        try:
            data, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            idx += 1
            continue
        before = len(calls)
        _collect_tool_calls(data, calls)
        idx = end if len(calls) > before else idx + 1


def extract_inline_tool_calls(content: str) -> list[dict[str, Any]]:
    """Algunos modelos (qwen2.5 incluido) a veces escriben la llamada como texto
    (<tool_call>{...}</tool_call>, bloques ```json o JSON embebido) en lugar de usar el campo nativo."""
    if not content:
        return []
    calls: list[dict[str, Any]] = []
    candidates = [m.group(1) for m in _TAG_RE.finditer(content)]
    if not candidates:
        candidates = [m.group(1) for m in _FENCE_RE.finditer(content)]

    for cand in candidates:
        try:
            data = json.loads(cand, strict=False)
            _collect_tool_calls(data, calls)
        except json.JSONDecodeError:
            _scan_json_tool_calls(cand, calls)

    if not calls:
        _scan_json_tool_calls(content, calls)
    return calls


def _normalize_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw, strict=False)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


# --------------------------------------------------------------------------- recuperación cuando se atasca
_EXIT_RE = re.compile(r"código de salida: (-?\d+)")
_GIVE_UP_RE = re.compile(
    r"p[ií]d[ae]melo|de otra (manera|forma)|reformul\w+|no (puedo|logro|consigo|me es posible)\b|"
    r"no tengo (la )?(capacidad|acceso)|lo siento,? (pero )?no\b|como (asistente|modelo|ia)\b|no he podido",
    re.IGNORECASE,
)


def _failed(obs: str) -> bool:
    """True si la observación de una herramienta indica un fallo real (ERROR o código de salida != 0)."""
    if obs.startswith("ERROR"):
        return True
    m = _EXIT_RE.search(obs[:80])
    return bool(m) and int(m.group(1)) != 0



_DELEGATE_RE = re.compile(r'(```(?:sh|bash|powershell|ps1|cmd|bat)|puedes ejecutar|puedes usar|aqu. tienes una versi.n|intenta ejecutar|ejecuta el siguiente)', re.I)

def _looks_like_delegating(text: str) -> bool:
    return bool(_DELEGATE_RE.search(text or ''))

def _looks_like_giving_up(text: str) -> bool:
    return len(text) < 600 and bool(_GIVE_UP_RE.search(text))


def _is_real_user(msg: dict[str, Any]) -> bool:
    """Un mensaje 'user' escrito por la persona (no los avisos internos del sistema)."""
    return msg.get("role") == "user" and not str(msg.get("content", "")).startswith(("SISTEMA:", "ERROR DEL SISTEMA:"))


def _short_args(arguments: Any) -> str:
    args = _normalize_args(arguments)
    return ", ".join(f"{k}={str(v)[:50]!r}" for k, v in args.items())


def _used_commands(attempts: list[tuple[str, str, str]], limit: int = 5) -> str:
    seen: list[str] = []
    for name, args, _ in attempts:
        item = f"{name}({args})"[:90]
        if item not in seen:
            seen.append(item)
    return "; ".join(seen[-limit:])


def _unstick_hint(strikes: int, prev_obs: str, attempts: list[tuple[str, str, str]]) -> str:
    if _failed(prev_obs):
        return (
            "AVISO DEL SISTEMA: Esa llamada ya FALLÓ antes con:\n"
            f"{prev_obs}\n"
            "PROHIBIDO repetirla. Cambia de ruta o de herramienta ahora mismo (por ejemplo, usa `listar_directorio` en la carpeta padre o `buscar_internet`)."
        )
    return (
        "AVISO DEL SISTEMA: Ya obtuviste este resultado:\n"
        f"{prev_obs}\n"
        "NO repitas la misma llamada. Avanza al siguiente paso o responde al usuario con esta información."
    )

def _stale_error_hint(count: int) -> str:
    return (
        f"[AVISO: este mismo error ya apareció {count} veces. Cambiar un detalle y repetir no ayuda: busca el "
        "error exacto con `buscar_internet`, lee la solución con `leer_url` o revisa otra posible causa antes "
        "de volver a intentarlo.]"
    )


def _nudge_message(attempts: list[tuple[str, str, str]]) -> str:
    used = _used_commands(attempts)
    return (
        "SISTEMA: No te rindas ni le pidas al usuario que reformule. Aún tienes herramientas: prueba un enfoque "
        "distinto (otro comando, buscar el error exacto con `buscar_internet` y leer la solución con `leer_url`, "
        "o revisar el archivo implicado con `leer_archivo`)."
        + (f" Ya probaste: {used}." if used else "")
        + " Llama a una herramienta ahora."
    )


def _attempts_report(attempts: list[tuple[str, str, str]], limit: int = 6) -> str:
    if not attempts:
        return "  (no llegué a ejecutar ninguna herramienta)"
    rows = []
    for i, (name, args, obs) in enumerate(attempts[-limit:], max(1, len(attempts) - limit + 1)):
        lines = [ln.strip() for ln in obs.splitlines() if ln.strip()]
        summary = (lines[-1] if lines else "(sin salida)")[:110]
        rows.append(f"  {i}. {name}({args[:70]}) → {summary}")
    return "\n".join(rows)


# --------------------------------------------------------------------------- agente
class Agent:
    def __init__(
        self,
        client: OllamaClient,
        ui: UI,
        max_iterations: int = 12,
        auto: bool = False,
        plan_mode: Optional[bool] = None,
        max_messages: int = 0,
        max_chars: int = 24000,
    ) -> None:
        self.client = client
        self.ui = ui
        self.max_iterations = max_iterations
        self.auto = auto                                    # True: no pide confirmación
        self.plan_mode = (not auto) if plan_mode is None else plan_mode
        self.max_messages = max_messages                    # 0 = conserva toda la sesión hasta /clear
        self.max_chars = max_chars                          # límite de seguridad para el contexto (~16384 tokens)
        self.messages: list[dict[str, Any]] = []
        self._temp_bump = 0.0
        self.cancel_event = None                               # sube la temperatura si el modelo se atasca
        self.reset()

    # ---- estado
    def reset(self) -> None:
        clear_read_files()
        self.messages.clear()
        self.messages.append({"role": "system", "content": self.build_system_prompt()})

    def set_mode(self, *, plan_mode: bool, auto: Optional[bool] = None) -> None:
        """Cambia entre /plan y /auto sin perder el historial de conversación."""
        self.plan_mode = plan_mode
        if auto is not None:
            self.auto = auto
        self._ensure_system_prompt()
        self.messages[0]["content"] = self.build_system_prompt()

    def _ensure_system_prompt(self) -> None:
        if not self.messages or self.messages[0].get("role") != "system":
            self.messages.insert(0, {"role": "system", "content": self.build_system_prompt()})

    def build_system_prompt(self) -> str:
        prompt = _base_prompt(plan_mode=self.plan_mode)
        instructions = load_project_instructions()
        if instructions:
            prompt += f"\n\n## Instrucciones del proyecto ({PROJECT_FILE})\n{instructions}"
        return prompt

    def history_chars(self) -> int:
        total = 0
        for m in self.messages:
            total += len(m.get("content") or "")
            if m.get("tool_calls"):
                total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        return total

    # ---- memoria persistente
    def _history_budget(self) -> int:
        """Caracteres que puede ocupar el historial (system incluido) sin desbordar num_ctx: se descuenta
        el espacio de los esquemas de herramientas y de la respuesta del modelo (~1500 tokens)."""
        ctx_chars = int(getattr(self.client, "num_ctx", 16384) * 3)
        schemas = len(json.dumps(tool_schemas(read_only=self.plan_mode), ensure_ascii=False))
        return max(6000, min(self.max_chars, ctx_chars - schemas - 4500))

    def _trim_history(self) -> None:
        """Conserva siempre el system prompt y los últimos turnos. Si no cabe, primero compacta las
        observaciones largas de turnos anteriores (se conserva lo conversado) y solo después descarta turnos."""
        self._ensure_system_prompt()
        budget = self._history_budget()

        def over() -> bool:
            return (
                (self.max_messages > 0 and len(self.messages) > self.max_messages)
                or self.history_chars() > budget
            )

        if not over():
            return

        # 1) Compacta observaciones antiguas (de turnos anteriores al último mensaje real del usuario).
        last_user = max((i for i, m in enumerate(self.messages) if i > 0 and _is_real_user(m)), default=0)
        for m in self.messages[1:last_user]:
            if m["role"] == "tool" and len(m.get("content") or "") > 800:
                m["content"] = m["content"][:800] + "\n[... recortado para ahorrar contexto ...]"

        # 2) Si aún no cabe, descarta turnos completos antiguos (los avisos internos no cuentan como turno).
        dropped = 0
        for min_keep_turns in (2, 1):
            while over():
                user_idx = [i for i, m in enumerate(self.messages) if i > 0 and _is_real_user(m)]
                if len(user_idx) <= min_keep_turns:
                    break
                dropped += user_idx[1] - 1
                del self.messages[1:user_idx[1]]

        # 3) Compactar observaciones del turno actual (salvo las dos más recientes) cuando hay > 3 llamadas.
        tool_idx = [i for i, m in enumerate(self.messages) if m["role"] == "tool"]
        if len(tool_idx) > 3 or self.history_chars() > budget:
            for i in tool_idx[:-2]:
                content = self.messages[i]["content"]
                if len(content) > 900:
                    self.messages[i]["content"] = content[:900] + "\n[... recortado para ahorrar contexto ...]"

        if dropped:
            self.ui.info(f"(historial recortado: {dropped} mensajes antiguos descartados por límite de contexto)")

    # ---- bucle principal
    def run(self, user_input: str) -> str:
        self._ensure_system_prompt()
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_input})
        self._temp_bump = 0.0
        try:
            return self._loop()
        except BaseException:
            if len(self.messages) == checkpoint + 1:
                del self.messages[checkpoint:]
            raise
        finally:
            self._temp_bump = 0.0

    def _last_observation_failed(self) -> bool:
        return bool(self.messages) and self.messages[-1].get("role") == "tool" and _failed(self.messages[-1].get("content") or "")

    def _fill_pending(self, calls: list[dict[str, Any]], text: str) -> None:
        """Cada tool_call del historial necesita su observación: se rellenan las que quedaron sin ejecutar."""
        for pending in calls:
            name = (pending.get("function") or {}).get("name", "?")
            self.messages.append({"role": "tool", "tool_name": name, "content": text})

    def _give_up(self, attempts: list[tuple[str, str, str]]) -> str:
        """Último recurso tras varios atascos: informe real de lo intentado (no un 'pídemelo de otra manera')."""
        msg = (
            "Me quedé atascado: repetí acciones o el mismo error varias veces sin avanzar, así que me detengo "
            "para no dar vueltas. Esto es lo que probé:\n"
            f"{_attempts_report(attempts)}\n"
            "Para destrabarlo: dame una pista concreta (ruta, nombre exacto del paquete o versión), pega el error "
            "completo o prueba con otro modelo (/model). Si escribes 'continúa' sigo desde aquí."
        )
        self.ui.warn("Atascado: detenido tras varios intentos distintos.")
        self.ui.stream_token(msg)
        self.ui.stream_end()
        self.messages.append({"role": "assistant", "content": msg})
        return msg

    def _loop(self) -> str:
        iteration = 0
        fake_tool_retries = 0
        giveup_nudges = 0
        strikes = 0                                  # veces que se atascó (llamada repetida o mismo error)
        seen_calls: dict[str, str] = {}              # firma de llamada -> resultado que obtuvo
        write_counts: dict[str, int] = {}
        fail_counts: dict[str, int] = {}             # inicio de un error -> veces que apareció
        attempts: list[tuple[str, str, str]] = []    # (herramienta, argumentos, resultado)
        while iteration < self.max_iterations:
            iteration += 1
            self._trim_history()
            reply, shown = self._ask()
            content: str = reply["content"]
            tool_calls: list[dict[str, Any]] = reply["tool_calls"]

            if not tool_calls:
                tool_calls = extract_inline_tool_calls(content)
                if tool_calls:
                    content = ""

            # Bloquea alucinaciones donde el modelo imita <tool_response> en vez de llamar una herramienta
            if not tool_calls and "<tool_response>" in content and fake_tool_retries < 3:
                fake_tool_retries += 1
                self.messages.append({"role": "assistant", "content": content})
                self.messages.append({
                    "role": "user",
                    "content": (
                        "ERROR DEL SISTEMA: No escribas `<tool_response>` tú mismo. "
                        "Debes invocar una herramienta real (como `ejecutar_comando` con `py` o `where py`, "
                        "o `escribir_archivo`) para diagnosticar y resolver el error."
                    ),
                })
                continue

            # El modelo se rinde ("pídemelo de otra manera", "no puedo") justo tras un fallo o un atasco:
            # en vez de aceptarlo, se le exige otro enfoque (máx. 2 veces por petición).
            if (
                not tool_calls and not self.plan_mode and giveup_nudges < 2 and content.strip()
                and (_looks_like_delegating(content) or ((strikes > 0 or giveup_nudges > 0 or self._last_observation_failed()) and _looks_like_giving_up(content)))
            ):
                giveup_nudges += 1
                self._temp_bump = min(0.6, self._temp_bump + 0.2)
                self.messages.append({"role": "assistant", "content": content})
                nudge_txt = (
                    ("PROHIBIDO dar comandos o bloques de codigo al usuario. APLICA TU MISMA la solucion llamando a ejecutar_comando o escribir_archivo. " + _nudge_message(attempts))
                    if self._last_observation_failed() else
                    "PROHIBIDO escribir bloques de codigo o comandos en el chat. No inventes errores: invoca directamente la herramienta que falta (como listar_directorio o ejecutar_comando) y responde breve."
                )
                self.messages.append({"role": "user", "content": nudge_txt})
                self.ui.warn("El modelo intentó rendirse; le pido que pruebe otro enfoque…")
                continue

            if (
                not tool_calls and not self.plan_mode and giveup_nudges < 2 and content.strip()
                and any(p in content.lower() for p in ("asistente de texto", "no tengo la capacidad", "no puedo acceder", "no puedo ejecutar", "manualmente en tu terminal", "```sh", "```bash", "```powershell", "```cmd"))
            ):
                giveup_nudges += 1
                self._temp_bump = min(0.6, self._temp_bump + 0.2)
                self.messages.append({"role": "assistant", "content": content})
                self.messages.append({"role": "user", "content": "ERROR: Eres Alexandria, un agente local con herramientas reales conectadas (`buscar_internet`, `leer_archivo`, `escribir_archivo`, `ejecutar_comando`). PROHIBIDO decir que eres un asistente de texto o dar comandos manuales. Llama AHORA MISMO a la herramienta correspondiente."})
                self.ui.warn("Alexandria intentó dar excusa de texto; forzando uso de herramienta...")
                continue

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self.messages.append(assistant_msg)

            if not tool_calls:
                if not content.strip():
                    if giveup_nudges < 2:
                        giveup_nudges += 1
                        self._temp_bump = min(0.6, self._temp_bump + 0.25)
                        self.messages.pop()  # quita el mensaje vacío del historial
                        self.messages.append({
                            "role": "user",
                            "content": (
                                "SISTEMA: Tu respuesta salió vacía. No te detengas en blanco: "
                                "si aún falta información, llama a `listar_directorio` o `buscar_internet` con parámetros nuevos; "
                                "si ya tienes los datos, escribe la respuesta final al usuario ahora."
                            ),
                        })
                        self.ui.warn("Respuesta vacía del modelo; reintentando con nuevo enfoque…")
                        continue
                    self.ui.warn("El modelo devolvió una respuesta vacía.")
                elif not shown:
                    self.ui.stream_token(content)
                    self.ui.stream_end()
                return content

            for idx, call in enumerate(tool_calls):
                try:
                    fn = call.get("function") or {}
                    name = fn.get("name", "?")
                    sig = json.dumps(fn, sort_keys=True, ensure_ascii=False)

                    if sig in seen_calls:
                        strikes += 1
                        self._temp_bump = min(0.6, 0.2 * strikes)
                        self.ui.warn(f"Bucle evitado ({strikes}/{MAX_STRIKES}): llamada duplicada a {name}; cambiando de enfoque…")
                        if strikes >= MAX_STRIKES:
                            self._fill_pending(tool_calls[idx:], "Detenido: la misma llamada se repetía en bucle.")
                            return self._give_up(attempts)
                        self.messages.append({
                            "role": "tool", "tool_name": name,
                            "content": _unstick_hint(strikes, seen_calls[sig], attempts),
                        })
                        continue

                    self._run_tool_call(call)
                    obs = self.messages[-1].get("content", "")
                    attempts.append((name, _short_args(fn.get("arguments")), obs))

                    if "Debes leer el archivo" not in obs:
                        if name in ("escribir_archivo", "reemplazar_texto"):
                            r_path = str((_normalize_args(fn.get("arguments"))).get("ruta", ""))
                            write_counts[r_path] = write_counts.get(r_path, 0) + 1
                            if write_counts[r_path] > 2:
                                strikes += 1
                                self.messages[-1]["content"] = obs + "\n\nERROR: Ya escribiste este archivo 2 veces en este turno. Pasa al siguiente paso o responde al usuario."
                            else:
                                seen_calls.clear()
                        elif name == "ejecutar_comando" and not _failed(obs):
                            cmd_str = str((_normalize_args(fn.get("arguments"))).get("comando", "")).lower()
                            if any(w in cmd_str for w in ("pip install", "del ", "rmdir ", "move ", "copy ", "mkdir ", "git ", "ren ")):
                                seen_calls.clear()
                        else:
                            seen_calls[sig] = obs[:400]

                    # Mismo error una y otra vez aunque se cambie un detalle (editar y reintentar).
                    if _failed(obs) and "Modo /plan" not in obs:
                        key = obs[:160]
                        fail_counts[key] = fail_counts.get(key, 0) + 1
                        if fail_counts[key] >= 3:
                            strikes += 1
                            self._temp_bump = min(0.6, 0.2 * strikes)
                            self.messages[-1]["content"] = obs + "\n\n" + _stale_error_hint(fail_counts[key])
                            if strikes >= MAX_STRIKES:
                                self._fill_pending(tool_calls[idx + 1:], "Detenido: el mismo error se repetía en bucle.")
                                return self._give_up(attempts)
                    elif not _failed(obs):
                        self._temp_bump = 0.0        # avanzó: vuelve la temperatura normal
                except KeyboardInterrupt:
                    for pending in tool_calls[idx:]:
                        name = (pending.get("function") or {}).get("name", "?")
                        self.messages.append({
                            "role": "tool", "tool_name": name,
                            "content": "Interrumpido por el usuario antes de completarse.",
                        })
                    raise

        msg = (
            f"Se alcanzó el límite de {self.max_iterations} iteraciones sin una respuesta final. "
            f"Esto es lo último que hice:\n{_attempts_report(attempts, 4)}\n"
            "Escribe 'continúa' para seguir desde aquí o sube el límite con /iter N."
        )
        self.ui.warn(msg)
        self.messages.append({"role": "assistant", "content": msg})
        return msg

    def _ask(self) -> tuple[dict[str, Any], bool]:
        """Una llamada al modelo con streaming. Devuelve (respuesta, texto_mostrado_en_vivo)."""
        state: dict[str, Any] = {"visible": None, "buf": ""}

        def on_token(piece: str) -> None:
            if getattr(self, 'cancel_event', None) is not None and self.cancel_event.is_set():
                raise KeyboardInterrupt()
            if state["visible"] is None:
                state["buf"] += piece
                head = state["buf"].lstrip()
                if not head:
                    return
                state["visible"] = not head.startswith(("{", "<tool_call", "<tool_response", "[{", "```"))
                if state["visible"]:
                    self.ui.thinking_stop()
                    self.ui.stream_token(state["buf"])
                state["buf"] = ""
            elif state["visible"]:
                state["buf"] += piece
                if any(tag in state["buf"] for tag in ("<tool_response", "<tool_call", "```json", "{\"name\":")):
                    state["visible"] = False
                    self.ui.stream_end()
                else:
                    self.ui.stream_token(piece)

        self._ensure_system_prompt()
        base_temp = self.client.temperature
        if self._temp_bump:                          # atascado: más variedad para salir del bucle
            self.client.temperature = min(0.9, base_temp + self._temp_bump)
        self.ui.thinking_start()
        anchored_messages = [dict(m) for m in self.messages]
        if anchored_messages and anchored_messages[-1].get("role") in ("user", "tool"):
            anchor = (
                "\n\n[NÚCLEO ALEXANDRIA | MODO: /plan (SOLO LECTURA) — No puedes escribir ni ejecutar comandos; investiga y propón el plan para /auto.]"
                if self.plan_mode else
                "\n\n[NÚCLEO ALEXANDRIA | MODO: /auto — Eres un agente autónomo con herramientas reales (escribir_archivo, reemplazar_texto, ejecutar_comando, buscar_internet). Nunca te excuses ni delegues al usuario: ejecuta el siguiente paso real.]"
            )
            anchored_messages[-1]["content"] = (anchored_messages[-1].get("content") or "") + anchor

        try:
            reply = self.client.chat(
                anchored_messages,
                tools=tool_schemas(read_only=self.plan_mode),
                on_token=on_token,
            )
        finally:
            self.client.temperature = base_temp
            self.ui.thinking_stop()
        if state["visible"]:
            self.ui.stream_end()
        return reply, bool(state["visible"])

    def _run_tool_call(self, call: dict[str, Any]) -> None:
        if getattr(self, 'cancel_event', None) is not None and self.cancel_event.is_set():
            raise KeyboardInterrupt()
        fn = call.get("function") or {}
        name = fn.get("name", "")
        args = _normalize_args(fn.get("arguments"))
        self.ui.tool_call(name, args)

        tool = TOOLS.get(name)
        if self.plan_mode and tool is not None and tool.dangerous:
            result = (
                "ERROR: Modo /plan (solo lectura) activo. No puedes ejecutar herramientas de "
                "escritura ni comandos. Propón el plan al usuario y pídele que active /auto."
            )
            self.ui.tool_result(name, result)
            self.messages.append({"role": "tool", "tool_name": name, "content": result})
            return

        if tool is not None and tool.dangerous and not self.auto:
            decision = self.ui.confirm(name, args)
            if decision == "all":
                self.auto = True
                self.ui.info("Modo automático ACTIVADO.")
            elif decision != "yes":
                result = (
                    "El usuario RECHAZÓ ejecutar esta acción. No la repitas; "
                    "pregúntale qué prefiere o propón una alternativa."
                )
                self.ui.tool_result(name, result)
                self.messages.append({"role": "tool", "tool_name": name, "content": result})
                return

        result = execute_tool(name, args)
        self.ui.tool_result(name, result)
        self.messages.append({"role": "tool", "tool_name": name, "content": result})
