"""Alexandria (Alex): agente de línea de comandos 100% local sobre Ollama.

Uso:
    python main.py
    python main.py --model qwen2.5-coder:7b --auto --max-iter 20
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import threading
import time
from typing import Any

from agent import AGENT_NAME, PROJECT_FILE, Agent, load_project_instructions
from ollama_client import DEFAULT_HOST, OllamaClient, OllamaError
from tools import TOOLS, web_search_status

try:  # historial y edición de línea en Linux/macOS
    import readline  # noqa: F401
    HAS_READLINE = True
except ImportError:  # Windows
    HAS_READLINE = False

try:
    import msvcrt  # consola interactiva nativa en Windows
    HAS_MSVCRT = True
except ImportError:
    msvcrt = None  # type: ignore[assignment]
    HAS_MSVCRT = False

DEFAULT_MODELS = ("qwen2.5:3b", "qwen2.5-coder:3b")
SUGGESTED_MODELS = ["qwen2.5:3b", "qwen2.5-coder:3b", "qwen2.5:7b", "qwen2.5-coder:7b"]

# --------------------------------------------------------------------------- colores ANSI
if os.name == "nt":
    os.system("")  # activa secuencias ANSI en la consola de Windows 10+
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x01|\x02")


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _code(n: str) -> str:
    return f"\033[{n}m" if USE_COLOR else ""


class C:
    RESET, BOLD, DIM = _code("0"), _code("1"), _code("2")
    RED, GREEN, YELLOW = _code("31"), _code("32"), _code("33")
    BLUE, MAGENTA, CYAN = _code("34"), _code("35"), _code("36")


def _rl(code: str) -> str:
    """Marca secuencias no imprimibles para que readline calcule bien el ancho del prompt."""
    return f"\001{code}\002" if (HAS_READLINE and code) else code


# --------------------------------------------------------------------------- spinner
class Spinner:
    def __init__(self) -> None:
        fancy = os.name != "nt" or bool(os.environ.get("WT_SESSION"))
        self.frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if fancy else "-\\|/"
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self._label = "pensando"
        self.enabled = USE_COLOR

    def start(self, label: str = "pensando") -> None:
        self._label = label
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_label(self, label: str) -> None:
        self._label = label

    def _run(self) -> None:
        i = 0
        while not self._stop.is_set():
            frame = self.frames[i % len(self.frames)]
            elapsed = time.time() - self._t0
            sys.stdout.write(f"\r{C.MAGENTA}{frame} {self._label}... {elapsed:.0f}s{C.RESET}\033[K")
            sys.stdout.flush()
            i += 1
            self._stop.wait(0.1)

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()


# --------------------------------------------------------------------------- UI de terminal
def _short(value: Any, limit: int = 80) -> str:
    if isinstance(value, str):
        if "\n" in value:
            return f"<{value.count(chr(10)) + 1} líneas, {len(value)} car.>"
        if len(value) > limit:
            return repr(value[: limit - 1] + "…")
    return repr(value)


class TerminalUI:
    def __init__(self) -> None:
        self.spinner = Spinner()
        self._line_open = False
        self.verbose = False

    # -- estado del modelo
    def thinking_start(self, label: str = "pensando") -> None:
        self.spinner.start(label)

    def thinking_update(self, label: str) -> None:
        self.spinner.set_label(label)

    def thinking_stop(self) -> None:
        self.spinner.stop()

    # -- respuesta en streaming
    def stream_token(self, text: str) -> None:
        if not self._line_open:
            sys.stdout.write(f"\n{C.BOLD}{C.CYAN}{AGENT_NAME.lower()} ›{C.RESET} ")
            self._line_open = True
        sys.stdout.write(text)
        sys.stdout.flush()

    def stream_end(self) -> None:
        if self._line_open:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._line_open = False

    # -- herramientas
    def tool_call(self, name: str, args: dict[str, Any]) -> None:
        rendered = ", ".join(f"{k}={_short(v)}" for k, v in args.items())
        print(f"{C.YELLOW}  ⚙ {name}({rendered}){C.RESET}")

    def tool_result(self, name: str, result: str) -> None:
        color = C.RED if result.startswith(("ERROR", "El usuario RECHAZ")) else C.DIM
        lines = result.splitlines() or ["(vacío)"]
        limit = len(lines) if self.verbose else 12
        for line in lines[:limit]:
            line = line if (self.verbose or len(line) <= 150) else line[:149] + "…"
            print(f"{color}  │ {line}{C.RESET}")
        if not self.verbose and len(lines) > 12:
            print(f"{color}  │ … (+{len(lines) - 12} líneas · Ctrl+T para ver todo){C.RESET}")

    def confirm(self, name: str, args: dict[str, Any]) -> str:
        print(f"{C.BOLD}{C.YELLOW}  ? Alexandria (Alex) quiere ejecutar una acción que modifica tu sistema:{C.RESET}")
        if name == "ejecutar_comando":
            print(f"    {C.BOLD}$ {args.get('comando', '')}{C.RESET}")
        elif name == "escribir_archivo":
            body = str(args.get("contenido", ""))
            lines = body.splitlines()
            print(f"    escribir {C.BOLD}{args.get('ruta', '?')}{C.RESET} ({len(lines)} líneas, {len(body)} car.)")
            for line in lines[:10]:
                print(f"{C.DIM}    + {line[:140]}{C.RESET}")
            if len(lines) > 10:
                print(f"{C.DIM}    + … (+{len(lines) - 10} líneas){C.RESET}")
        elif name == "reemplazar_texto":
            old_lines = str(args.get("texto_viejo", "")).splitlines()
            new_lines = str(args.get("texto_nuevo", "")).splitlines()
            print(f"    editar {C.BOLD}{args.get('ruta', '?')}{C.RESET} (-{len(old_lines)} / +{len(new_lines)} líneas)")
            for line in old_lines[:5]:
                print(f"{C.RED}    - {line[:140]}{C.RESET}")
            for line in new_lines[:5]:
                print(f"{C.GREEN}    + {line[:140]}{C.RESET}")
        try:
            answer = input(f"  {C.BOLD}¿Permitir?{C.RESET} [s]í / [n]o / [t]odo (activar /auto): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return "no"
        if answer in ("s", "si", "sí", "y", "yes"):
            return "yes"
        if answer in ("t", "todo", "a", "all"):
            return "all"
        return "no"

    # -- mensajes
    def info(self, text: str) -> None:
        print(f"{C.DIM}{text}{C.RESET}")

    def warn(self, text: str) -> None:
        print(f"{C.YELLOW}⚠ {text}{C.RESET}")

    def error(self, text: str) -> None:
        print(f"{C.RED}✖ {text}{C.RESET}")


# --------------------------------------------------------------------------- comandos internos
HELP_TEXT = """Comandos:
  /help            muestra esta ayuda
  /plan            activa modo solo lectura (oculta herramientas de escritura/comandos)
  /auto            activa modo edición/ejecución automática (sin confirmaciones)
  /history         muestra el historial de la conversación en memoria
  /clear           borra la memoria de la conversación (recarga AGENT.md)
  /model [nombre]  muestra o cambia el modelo (ej. /model qwen2.5-coder:7b)
  /iter N          cambia el máximo de iteraciones del bucle del agente
  /ctx             muestra el uso de memoria de la conversación
  /tools           lista las herramientas disponibles
  /exit            sale (también Ctrl+D)

Atajos en consola Windows:
  ↑ / ↓            navega por el historial de mensajes anteriores
  Ctrl+L           limpia la pantalla
  Ctrl+P           alterna entre /plan y /auto
  Ctrl+T           alterna vista detallada (ver/ocultar proceso en vivo)
  Ctrl+C           cancela la entrada o ejecución actual sin cerrar el programa

Escribe cualquier otra cosa para hablar con Alexandria (Alex)."""


def resolve_model(client: OllamaClient, wanted: str, installed: list[str]) -> str | None:
    if wanted in installed:
        return wanted
    return next((m for m in installed if m.split(":")[0] == wanted), None)


def cmd_model(arg: str, client: OllamaClient, ui: TerminalUI) -> None:
    try:
        installed = client.list_models()
    except OllamaError as exc:
        ui.error(str(exc))
        return

    if not arg:
        print(f"Modelos instalados (activo: {C.BOLD}{client.model}{C.RESET}):")
        for i, name in enumerate(installed, 1):
            mark = f"{C.GREEN}*{C.RESET}" if name == client.model else " "
            print(f"  {mark} {i}. {name}")
        missing = [m for m in SUGGESTED_MODELS if m not in installed]
        if missing:
            ui.info("Sugeridos sin instalar: " + ", ".join(f"{m} (ollama pull {m})" for m in missing))
        try:
            arg = input("Número o nombre (Enter para cancelar): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not arg:
            return

    if arg.isdigit():
        idx = int(arg) - 1
        if not 0 <= idx < len(installed):
            ui.error("Número fuera de rango.")
            return
        arg = installed[idx]

    match = resolve_model(client, arg, installed)
    if match is None:
        ui.error(f"El modelo '{arg}' no está instalado. Ejecuta: ollama pull {arg}")
        return
    client.model = match
    ui.info(f"Modelo activo: {match}")


def _print_history(agent: Agent, ui: TerminalUI) -> None:
    turns = [m for m in agent.messages if m.get("role") != "system"]
    if not turns:
        ui.info("Historial vacío (solo system prompt cargado).")
        return
    ui.info(f"Historial en memoria ({len(turns)} mensajes, ~{agent.history_chars()} car.):")
    for idx, msg in enumerate(turns, 1):
        role = msg.get("role", "?")
        content = (msg.get("content") or "").strip().replace("\n", " ")
        preview = content[:100] + ("…" if len(content) > 100 else "")
        if role == "user":
            print(f"  {C.GREEN}{idx}. [tú]{C.RESET} {preview}")
        elif role == "assistant":
            calls = msg.get("tool_calls") or []
            if calls:
                names = ", ".join((c.get("function") or {}).get("name", "?") for c in calls)
                extra = f" | {preview}" if preview else ""
                print(f"  {C.CYAN}{idx}. [alex]{C.RESET} ⚙ {names}{extra}")
            else:
                print(f"  {C.CYAN}{idx}. [alex]{C.RESET} {preview}")
        elif role == "tool":
            tname = msg.get("tool_name", "tool")
            print(f"  {C.DIM}{idx}. [{tname}] {preview}{C.RESET}")


def toggle_plan_auto(agent: Agent, ui: TerminalUI) -> None:
    """Alterna entre /plan (solo lectura) y /auto (edición/ejecución)."""
    if agent.plan_mode:
        agent.set_mode(plan_mode=False, auto=True)
        ui.warn("Modo /auto ACTIVADO: herramientas de escritura habilitadas (sin confirmación).")
    else:
        agent.set_mode(plan_mode=True, auto=False)
        ui.info("Modo /plan ACTIVADO (solo lectura): herramientas de escritura y comandos ocultos.")


def handle_command(line: str, agent: Agent, client: OllamaClient, ui: TerminalUI) -> bool:
    """Devuelve False si hay que salir."""
    cleaned = line.strip()
    cmd, _, arg = cleaned.partition(" ")
    cmd, arg = cmd.lower(), arg.strip()

    if cmd in ("/exit", "/quit", "/salir"):
        ui.info("Saliendo de Alexandria (Alex)...")
        return False
    if cmd == "/help":
        print(HELP_TEXT)
    elif cmd == "/clear":
        agent.reset()
        ui.info("Memoria borrada y AGENT.md recargado.")
    elif cmd == "/model":
        cmd_model(arg, client, ui)
    elif cmd == "/plan":
        agent.set_mode(plan_mode=True, auto=False)
        ui.info("Modo /plan ACTIVADO (solo lectura): herramientas de escritura y comandos ocultos.")
    elif cmd == "/auto":
        agent.set_mode(plan_mode=False, auto=True)
        ui.warn("Modo /auto ACTIVADO: herramientas de escritura habilitadas (sin confirmación).")
    elif cmd == "/history":
        _print_history(agent, ui)
    elif cmd == "/iter":
        if arg.isdigit() and int(arg) > 0:
            agent.max_iterations = int(arg)
            ui.info(f"Máximo de iteraciones: {agent.max_iterations}")
        else:
            ui.info(f"Máximo de iteraciones actual: {agent.max_iterations}. Uso: /iter N")
    elif cmd == "/ctx":
        ui.info(
            f"{len(agent.messages)} mensajes, ~{agent.history_chars()} de {agent.max_chars} caracteres "
            f"(num_ctx={client.num_ctx}, modelo={client.model})"
        )
    elif cmd == "/tools":
        for tool in TOOLS.values():
            if agent.plan_mode and tool.dangerous:
                flag = f"{C.DIM}(oculta en /plan){C.RESET}"
            elif tool.dangerous:
                flag = f"{C.YELLOW}(pide confirmación){C.RESET}"
            else:
                flag = ""
            print(f"  {C.BOLD}{tool.name}{C.RESET} {flag}\n    {C.DIM}{tool.description}{C.RESET}")
    else:
        ui.warn(f"Comando desconocido: {cmd}. Escribe /help.")
    return True


# --------------------------------------------------------------------------- entrada consola Windows
class ConsoleReader:
    """Lector de líneas con historial (↑/↓) y atajos en Windows (msvcrt) con fallback a input()."""

    def __init__(self) -> None:
        self.history: list[str] = []
        self._prev_cursor_row = 0

    def _clear_screen(self) -> None:
        if USE_COLOR:
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
        else:
            os.system("cls" if os.name == "nt" else "clear")
        self._prev_cursor_row = 0

    def _redraw(self, prompt: str, buf: str, cursor: int) -> None:
        cols = shutil.get_terminal_size((80, 24)).columns
        plen = _visible_len(prompt)

        # Sube hasta la fila donde empezó el prompt anterior y limpia hacia abajo
        if self._prev_cursor_row > 0:
            sys.stdout.write(f"\033[{self._prev_cursor_row}A")
        sys.stdout.write(f"\r\033[J{prompt}{buf}")

        # Calcula la posición (fila, columna) donde debe quedar el cursor
        total_pos = plen + len(buf)
        target_pos = plen + cursor
        end_row = total_pos // cols
        target_row = target_pos // cols
        target_col = target_pos % cols

        # Si el texto termina justo en el borde derecho, la terminal baja una línea extra
        if total_pos > 0 and total_pos % cols == 0:
            sys.stdout.write(" \b")

        row_diff = end_row - target_row
        if row_diff > 0:
            sys.stdout.write(f"\033[{row_diff}A")
        sys.stdout.write("\r")
        if target_col > 0:
            sys.stdout.write(f"\033[{target_col}C")

        sys.stdout.flush()
        self._prev_cursor_row = target_row

    def read_line(self, prompt_fn: Any, on_toggle_mode: Any, on_toggle_verbose: Any = None) -> str:
        if os.name != "nt" or not HAS_MSVCRT or not sys.stdin.isatty():
            return input(prompt_fn())

        buf = ""
        cursor = 0
        hist_idx = len(self.history)
        draft = ""
        self._prev_cursor_row = 0
        prompt = prompt_fn()
        sys.stdout.write(prompt)
        sys.stdout.flush()

        while True:
            ch = msvcrt.getwch()  # type: ignore[union-attr]

            # Teclas extendidas (flechas, Inicio, Fin, Supr)
            if ch in ("\x00", "\xe0"):
                ext = msvcrt.getwch()  # type: ignore[union-attr]
                if ext == "H":  # Flecha arriba
                    if self.history and hist_idx > 0:
                        if hist_idx == len(self.history):
                            draft = buf
                        hist_idx -= 1
                        buf = self.history[hist_idx]
                        cursor = len(buf)
                        self._redraw(prompt, buf, cursor)
                elif ext == "P":  # Flecha abajo
                    if hist_idx < len(self.history):
                        hist_idx += 1
                        buf = draft if hist_idx == len(self.history) else self.history[hist_idx]
                        cursor = len(buf)
                        self._redraw(prompt, buf, cursor)
                elif ext == "K":  # Flecha izquierda
                    if cursor > 0:
                        cursor -= 1
                        self._redraw(prompt, buf, cursor)
                elif ext == "M":  # Flecha derecha
                    if cursor < len(buf):
                        cursor += 1
                        self._redraw(prompt, buf, cursor)
                elif ext == "G":  # Inicio
                    cursor = 0
                    self._redraw(prompt, buf, cursor)
                elif ext == "O":  # Fin
                    cursor = len(buf)
                    self._redraw(prompt, buf, cursor)
                elif ext == "S":  # Supr
                    if cursor < len(buf):
                        buf = buf[:cursor] + buf[cursor + 1:]
                        self._redraw(prompt, buf, cursor)
                continue

            if ch in ("\r", "\n"):
                # Al pegar texto multilínea, convierte saltos internos en espacios
                if msvcrt.kbhit():  # type: ignore[union-attr]
                    buf = buf[:cursor] + " " + buf[cursor:]
                    cursor += 1
                    self._redraw(prompt, buf, cursor)
                    continue
                sys.stdout.write("\n")
                sys.stdout.flush()
                if buf.strip() and (not self.history or self.history[-1] != buf):
                    self.history.append(buf)
                return buf

            if ch == "\x03":  # Ctrl+C
                sys.stdout.write("^C\n")
                sys.stdout.flush()
                raise KeyboardInterrupt

            if ch in ("\x04", "\x1a"):  # Ctrl+D / Ctrl+Z
                if not buf:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    raise EOFError
                continue

            if ch == "\x0c":  # Ctrl+L (limpiar pantalla)
                self._clear_screen()
                self._redraw(prompt, buf, cursor)
                continue

            if ch == "\x10":  # Ctrl+P (alternar /plan <-> /auto)
                sys.stdout.write("\n")
                sys.stdout.flush()
                self._prev_cursor_row = 0
                on_toggle_mode()
                prompt = prompt_fn()
                self._redraw(prompt, buf, cursor)
                continue

            if ch == "\x14" and on_toggle_verbose:  # Ctrl+T (alternar vista detallada)
                sys.stdout.write("\n")
                sys.stdout.flush()
                self._prev_cursor_row = 0
                on_toggle_verbose()
                prompt = prompt_fn()
                self._redraw(prompt, buf, cursor)
                continue

            if ch in ("\x08", "\x7f"):  # Backspace
                if cursor > 0:
                    buf = buf[:cursor - 1] + buf[cursor:]
                    cursor -= 1
                    self._redraw(prompt, buf, cursor)
                continue

            if ch == "\x1b":  # Escape: limpia la línea actual
                buf = ""
                cursor = 0
                self._redraw(prompt, buf, cursor)
                continue

            if ch >= " ":
                buf = buf[:cursor] + ch + buf[cursor:]
                cursor += 1
                self._redraw(prompt, buf, cursor)


# --------------------------------------------------------------------------- arranque
def banner(agent: Agent, client: OllamaClient) -> None:
    print(f"{C.BOLD}{C.MAGENTA}")
    print("  ╔══════════════════════════════╗")
    print("  ║   ●   B L A C K H O L E   ●  ║")
    print("  ╚══════════════════════════════╝" + C.RESET)
    print(f"{C.DIM}  Agente local sobre Ollama · sin frameworks · sin nube{C.RESET}")
    print(f"  modelo : {C.BOLD}{client.model}{C.RESET}   host: {client.host}")
    print(f"  carpeta: {os.getcwd()}")
    instr = load_project_instructions()
    print(f"  {PROJECT_FILE}: " + (f"{C.GREEN}cargado{C.RESET}" if instr else f"{C.DIM}no encontrado{C.RESET}"))
    if agent.plan_mode:
        mode = f"{C.CYAN}/plan (solo lectura){C.RESET}"
    elif agent.auto:
        mode = f"{C.YELLOW}/auto (sin confirmaciones){C.RESET}"
    else:
        mode = "seguro (pide confirmación)"
    print(f"  modo   : {mode}   iteraciones máx.: {agent.max_iterations}")
    print(f"  búsqueda: {web_search_status()}")
    print(f"{C.DIM}  /help · Ctrl+P /plan<->/auto · Ctrl+T vista detallada · Ctrl+L limpia{C.RESET}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Alexandria (Alex): agente CLI local sobre Ollama.")
    p.add_argument("--model", default=os.environ.get("OLLAMA_MODEL"), help="modelo de Ollama (def. qwen2.5:3b o qwen2.5-coder:3b)")
    p.add_argument("--host", default=os.environ.get("OLLAMA_HOST", DEFAULT_HOST))
    p.add_argument("--max-iter", type=int, default=12, help="máximo de iteraciones del bucle (def. 12)")
    p.add_argument("--num-ctx", type=int, default=16384, help="ventana de contexto de Ollama (def. 16384)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--auto", action="store_true", help="ejecutar sin pedir confirmación")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    host = args.host if args.host.startswith("http") else f"http://{args.host}"
    explicit_model = args.model
    initial_model = explicit_model or DEFAULT_MODELS[0]
    client = OllamaClient(host=host, model=initial_model, num_ctx=args.num_ctx, temperature=args.temperature)
    ui = TerminalUI()
    agent = Agent(
        client, ui,
        max_iterations=args.max_iter,
        auto=args.auto,
        max_chars=int(args.num_ctx * 3),  # ~3 caracteres por token para aprovechar num_ctx=16384
    )

    # Comprobación previa: Ollama arriba y modelo instalado.
    try:
        installed = client.list_models()
        candidates = [explicit_model] if explicit_model else list(DEFAULT_MODELS)
        match = next((m for cand in candidates if (m := resolve_model(client, cand, installed))), None)
        if match:
            client.model = match
        else:
            ui.warn(f"El modelo '{client.model}' no está instalado. Ejecuta: ollama pull {client.model}  (o usa /model)")
    except OllamaError as exc:
        ui.warn(str(exc))

    banner(agent, client)
    reader = ConsoleReader()

    def build_prompt() -> str:
        prompt = f"{_rl(C.BOLD + C.GREEN)}tú{_rl(C.RESET)}"
        if agent.plan_mode:
            prompt += f" {_rl(C.CYAN)}[plan]{_rl(C.RESET)}"
        elif agent.auto:
            prompt += f" {_rl(C.YELLOW)}[auto]{_rl(C.RESET)}"
        return prompt + f"{_rl(C.BOLD + C.GREEN)} ›{_rl(C.RESET)} "

    def toggle_verbose() -> None:
        ui.verbose = not ui.verbose
        estado = "ACTIVADA (mostrando código y salida completa)" if ui.verbose else "DESACTIVADA (vista compacta)"
        ui.info(f"Vista detallada (Ctrl+T) {estado}.")

    while True:
        try:
            line = reader.read_line(build_prompt, lambda: toggle_plan_auto(agent, ui), toggle_verbose).strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            ui.info("Entrada cancelada (usa /exit o Ctrl+D para salir).")
            continue

        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(line, agent, client, ui):
                break
            continue

        try:
            agent.run(line)
            print()
        except KeyboardInterrupt:
            ui.stream_end()
            ui.warn("Interrumpido por el usuario.")
        except OllamaError as exc:
            ui.stream_end()
            ui.error(str(exc))

    ui.info("Hasta luego.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

